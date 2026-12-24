import numpy as np


def fit_constant(y_train):
    """M0: the same score for every window, the training positive fraction."""
    return float(np.mean(y_train))


def predict_constant(rate, n):
    return np.full(n, rate, dtype="float64")