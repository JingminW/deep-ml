import numpy as np

def get_random_subsets(X, y, n_subsets, replacements=True):
    n = X.shape[0]
    subset_size = n if replacements else n // 2
    subsets = []

    for i in range(n_subsets):
        subset_inds = np.random.choice(n, subset_size, replace = replacements)
        X_subset = X[subset_inds]
        y_subset = y[subset_inds]
        subsets.append((X_subset.tolist(), y_subset.tolist()))

    return subsets