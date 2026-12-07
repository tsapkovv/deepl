import numpy as np
from sklearn.datasets import load_iris

def load_data():
    iris = load_iris()
    X, y = iris.data.astype(np.float64), iris.target.astype(np.int64)

    rng = np.random.default_rng(0)
    train_idx, test_idx = [], []
    for cls in (0, 1, 2):
        idx = np.flatnonzero(y == cls)
        idx = rng.permutation(idx)
        train_idx.extend(idx[:35])
        test_idx.extend(idx[35:])

    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, y_train, X_test, y_test
