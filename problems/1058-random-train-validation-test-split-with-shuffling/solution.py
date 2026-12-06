import numpy as np

def random_split(data: np.ndarray, train_frac: float, validation_frac: float, seed: int = 123) -> list:
    """
    Randomly split a dataset into train, validation, and test subsets.
    """
    n, _ = data.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    train_end = int(n * train_frac)
    val_end = train_end + int(n * validation_frac)

    train = data[perm[:train_end]]
    val = data[perm[train_end:val_end]]
    test = data[perm[val_end:]]

    return [train, val, test]