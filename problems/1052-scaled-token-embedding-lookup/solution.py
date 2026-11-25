import numpy as np

def scaled_embedding_lookup(token_ids, embedding_matrix):
    """
    Args:
        token_ids: array-like of shape (batch_size, seq_len) with integer token ids.
        embedding_matrix: array-like of shape (vocab_size, emb_dim).

    Returns:
        Nested list of shape (batch_size, seq_len, emb_dim) with values rounded to 4 decimals.
    """
    token_ids = np.array(token_ids)
    embedding_matrix = np.array(embedding_matrix)
    nested_list = embedding_matrix[token_ids]
    return nested_list * np.sqrt(embedding_matrix.shape[1])
